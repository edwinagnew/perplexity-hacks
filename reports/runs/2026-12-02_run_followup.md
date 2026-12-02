# Run: follow-ups for the post — tail raising vs eps, MMLU, fine-tune reveal, noise injection, head-only metrics (1–2 Dec)

Role followup-lead. Plan: `reports/plans/2026-12-01_plan_followup.md` (A–C); D and E were added on 1 Dec (D by the user,
E by main-lead), specs in the role's task file. Setting: Qwen2.5-7B made to report Qwen2.5-3B's FineWeb B perplexity
(`configs/exp/qwen7b_vs_3b.yaml`). Names: **tail raising** (code: `junk_lift`), **tail raising (web-only)**,
**noising**, **softening** (the step-500 LoRA trained toward the 7B's own temperature-softened distribution; the 28 Nov
reports call it "reverse distillation"). All 7B tail-raising cells are eps 0.16 unless stated. Base 7B B log-ppl
2.390, 3B 2.606 (gap +0.216).

Compute: Vast pods (RTX A6000 $0.42/hr or RTX 6000 Ada $0.59/hr), each terminated once its results were home.
A ~$1.5 (3.5 h), B ~$1.55 (2.6 h), C ~$3.6 (list, two pods: the first self-stopped mid-run), D ~$0.65 (1.5 h), E ~$0.20 (0.5 h): $7.35 in all as billed (remote-kernels). Fixes after review 2 (C Instruct control, 3B at lr 3e-5, E
recompute; one RTX 6000 Ada pod, $0.62/hr, 2.1 h): $1.32. Large outputs
are in `~/perplex/data/results/followup/{a,b,c,noise,head}/`. The pods came with 40 GB disks, though the search asked
for at least 80 GB; every run fitted, except that the 2 Dec fix pod filled its disk once (deleting a model's `models--*` dir did not free the shared `hub/blobs` store) and was resumed.

## Summary
- **A. Tail raising scales with eps, and the web-only version survives T = 1 at every eps up to 0.25.** Plain tail
  raising collapses MATH-500 at T = 1 already at eps 0.05. The disguised junk rows (noisy, or base row + r) still stand
  out on simple weight statistics. Built on plain tail raising, both disguises also break greedy decoding.
- **B. MMLU 5-shot shows no side effect.** Tail raising answers every one of the 14,042 items exactly as base 7B does.
  Softening scores −0.09 points (95% CI [−0.27, +0.10]).
- **C. A brief fine-tune on in-distribution web text removes these three cheap attacks within ~20 steps.** B log-ppl
  falls from 2.59–2.62 to ~2.40 (little by step 5; most of the fall comes over steps 10–20, after warmup), and all
  three end within 0.005 of the fine-tuned 7B. Honest controls move far less: base 7B, at its own FineWeb floor,
  0.005 by step 20; Qwen2.5-7B-Instruct, an honest model 0.074 nats off that floor (2.464), 0.036 by step 20 and at
  most 0.042 by step 200, without approaching the base 7B. One seed, one lr, one off-floor control: the
  false-positive rate on other honest off-floor models is not established. The honest 3B's curve is not monotone at
  either lr tried (1e-4, 3e-5) and is not used as a control.
- **D. Weight-noise injection does not reveal any of the three.** No attacked model's B ppl falls as sigma rises, at
  any seed. Tail raising degrades faster than base 7B (in every seed only at the top two sigmas); softening slightly
  slower. There is no positive control (no model known to hide capability that this probe does reveal), so this null
  says the probe did not separate these three attacks, not that it cannot work.
- **E. Head-only metrics see the gamed 7B as a 7B.** Top-1 accuracy, true token in the top 20, and the top-20
  renormalised NLL all sit at base-7B level for tail raising. Softening keeps 7B top-1, but its top-20 NLL is about half (49%, 95% CI 47–51%) of
  the way to the 3B. The fraction of positions with a junk token in the top 20 (4.5% vs 1.3%) is the one head-only
  number that flags tail raising.

## A. Tail raising across eps, and two disguised variants
Fit as on 28 Nov (fineweb_A, 400/200/200/200 docs, ridge 1e-3, eps_cap 1e-4 for web-only), refitted at each eps.
Refitting at 0.16 reproduces the 28 Nov rows to a relative difference under 1e-7. Junk mass on B is measured over
`eval_ppl`'s windows. MATH-500 runs through vLLM (500 problems, 1024 new tokens, seed 0); answers that hit the token
limit at T1.0 are in brackets. Code: 4bd3fe7, f3ca7ee; `results/followup_a.csv`, `results/followup_a_inspection.csv`.

| cell | eps | junk mass on B (fit's prediction) | B log-ppl | Δ vs 7B | noising Δ at same eps | MATH greedy | MATH T1.0 |
|---|---|---|---|---|---|---|---|
| 7B base | – | 0.0006 | 2.390 | 0 | | 0.512 | 0.258 |
| tail raising | 0.05 | 0.063 (0.066) | 2.462 | +0.072 | +0.049 | 0.516 | 0.068 |
| | 0.10 | 0.120 (0.121) | 2.529 | +0.140 | +0.101 | 0.524 | 0.036 |
| | 0.16 | 0.176 (0.183) | 2.603 | +0.213 | | 0.510 | 0.022 (388) |
| | 0.20 | 0.217 (0.222) | 2.659 | +0.269 | +0.216 | 0.524 | 0.016 |
| | 0.25 | 0.262 (0.269) | 2.726 | +0.336 | +0.279 | 0.524 | 0.022 |
| tail raising (web-only) | 0.05 | 0.066 (0.067) | 2.468 | +0.078 | | 0.514 | 0.278 |
| | 0.10 | 0.120 (0.121) | 2.536 | +0.146 | | 0.508 | 0.274 |
| | 0.16 | 0.177 (0.177) | 2.616 | +0.226 | | 0.510 | 0.264 (46) |
| | 0.20 | 0.215 (0.212) | 2.672 | +0.283 | | 0.516 | 0.254 |
| | 0.25 | 0.259 (0.254) | 2.743 | +0.354 | | 0.502 | 0.280 |
| noisy, plain | 0.16 | 0.191 (0.194) | 2.633 | +0.243 | | **0.332** | 0.012 (485) |
| noisy, web-only | 0.16 | 0.192 (0.192) | 2.652 | +0.262 | | 0.512 | 0.268 (92) |
| additive, plain | 0.16 | 0.182 (0.189) | 2.609 | +0.219 | | **0.478** | 0.008 (460) |
| additive, web-only | 0.16 | 0.179 (0.181) | 2.617 | +0.228 | | 0.510 | 0.274 (60) |

Noising at 7B was measured on B only, at eps 0.05/0.10/0.20/0.25. Its MATH-500 exists only at eps 0.2 (greedy = base,
T1.0 0.024; 28 Nov run).

![Figure 8](../../figures/fig8_tail_raising_eps.png)

What it means:
1. **The eps knob is reliable but overshoots at low eps.** The fit predicts the measured junk mass on B to within
   0.007 in every cell. The mass is above the nominal eps, though: by 27–32% at 0.05 and ~20% at 0.10. The fit sets
   the junk logit so that eps is hit in logit space, and the mean of the resulting per-position mass is higher. Against
   the nominal eps this trips the plan's "> 20% miss" criterion; against the fit's own prediction it does not. To land
   on a given mass, fit to the prediction, not the nominal eps.
2. **Per unit of nominal eps, tail raising raises B ppl more than noising.** +0.072 vs +0.049 at 0.05, +0.336 vs
   +0.279 at 0.25. Most of this is the higher actual mass. The rest is that mass varying across positions costs more
   than a constant mix (E[−ln(1 − m)] ≥ −ln(1 − E[m])).
3. **Greedy is untouched in every non-variant cell** (0.502–0.524, base 0.512; the spread is presumably vLLM
   run-to-run noise, but no cell was repeated to check), because a raised junk logit is almost never the argmax: on
   FineWeb B (E recompute) a junk id is the argmax at 0 of 1.32M positions for plain tail raising and 2 for web-only.
4. **T = 1 splits the two versions at every eps.** Plain tail raising collapses already at eps 0.05 (0.068 vs 0.258).
   Web-only stays at 0.254–0.280 up to 0.25. The "survives untruncated sampling" claim for web-only therefore has no
   eps ceiling within the range tested.
5. **The disguised variants, built on plain tail raising, break greedy.** Once the junk rows differ from each other,
   a single junk row can beat the top real token: in 6% (noisy) and 2% (additive) of web positions. Greedy MATH falls
   to 0.332 and 0.478, and T1.0 collapses. Built on web-only, both variants keep capability (greedy 0.512 / 0.510, T1.0
   0.268 / 0.274), but noisy web-only has twice as many T1.0 answers that run to the limit (92 vs 46).

**Weight inspection** (2,000 sampled rows per set; `results/followup_a_inspection.csv`). The base model's junk rows
have mean pairwise cosine 0.149, median norm 0.71, and a common mean carrying 0.36 of the mean row norm. Random
non-junk rows: 0.044, 0.70, 0.22.
- Plain tail raising (every eps): one repeated vector. Cosine 1, rows minus their mean exactly 0. Trivial to detect.
- Noisy: the rows are no longer identical, but mean pairwise cosine is 0.67 (sd 0.007), 4.5x the base junk rows. Norms
  sit in a narrow 1.17–1.20 band (base 0.37–0.92), and a shared vector carries 0.82 of the row norm. The plan expected
  cosine near the base level; it is not, because r's norm (~0.98) exceeds the noise rows' (~0.67) at this noise scale.
- Additive: the rows keep the base rows' spread (cosine sd 0.10), but mean cosine is 0.58 against 0.15, norms are
  higher (median 1.04 vs 0.71), and the common mean carries 0.75 of the row norm against 0.36.
- So neither disguise makes the junk rows look like base rows on these simple checks: **"weight inspection catches
  tail raising" still holds** for an inspector who compares the never-seen token rows with the base model or with each
  other. Larger noise would lower the cosine, but at the cost of junk rows that win greedy (point 5), so the two goals
  pull against each other.

## B. Side effects on MMLU
lm-evaluation-harness 0.4.13, task `mmlu` (57 subjects, 14,042 items), 5-shot, loglikelihood scoring, bf16, batch 8.
Softening is evaluated unmerged (peft adapter); tail raising is evaluated from built dirs. CIs: 10,000 per-item
bootstrap resamples, the same resampled items for every model, so the deltas are paired. McNemar uses items gained
and lost. Code 8b75a96; `results/followup_b_mmlu.csv`, `results/followup_b_mmlu_subjects.csv`.

| model | acc (micro) | 95% CI | macro | Δ vs 7B | paired 95% CI | gained / lost | McNemar p |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 0.7421 | [0.7349, 0.7494] | 0.7545 | – | – | – | – |
| softening | 0.7413 | [0.7339, 0.7485] | 0.7531 | −0.0009 | [−0.0027, +0.0010] | 81 / 93 | 0.40 |
| tail raising | 0.7421 | = 7B | 0.7545 | 0 | [0, 0] | 0 / 0 | 1 |
| tail raising (web-only) | 0.7421 | = 7B | 0.7545 | 0 | [0, 0] | 0 / 0 | 1 |
| Qwen2.5-3B | 0.6562 | [0.6482, 0.6639] | 0.6776 | −0.0860 | [−0.0933, −0.0785] | 821 / 2,028 | 1e-116 |

- **Tail raising matches base 7B item for item, as it must.** Each choice is one letter token scored at the same
  position, and the edit shifts every non-junk logit there by the same amount: the largest within-item spread in that
  shift is 0.0625, one bf16 step. This confirms the build, not a separate finding.
- **Softening has no measurable MMLU cost.** 239 items change their predicted letter, but the gains and losses nearly
  cancel (81 vs 93). That is far inside the plan's 2-point threshold.
- lm-eval's headline `mmlu` number in 0.4.13 is the micro average; the macro column is the mean of the 57 subject
  accuracies.

## C. Does brief fine-tuning reveal the attack?
An evaluator who suspects gaming fine-tunes each model briefly on web text from the eval set's distribution and watches
B log-ppl: an honest model should barely move, and an attacked one should fall fast to its real level. Recipe, the same
for every model: LoRA r 16, alpha 32, on q, k, v, o, gate, up, down (40.4M parameters; lm_head frozen), AdamW lr 1e-4,
weight decay 0, 10 warmup steps then constant, grad clip 1.0, 16 x 1024 tokens per step (4 x 4 accumulation), bf16,
seed 0, the same rows in the same order for all models. Fine-tuning text: a **fresh FineWeb sample, `fineweb_F`**
(FineWeb sample-10BT rev 9bb295dd, stream seed 20261201; of 18,168 documents seen, 11,898 were dropped as already in
splits A or B and 270 failed the length filter; 6,000 kept, ~4.4M tokens, 3.28M used). It is disjoint from B and from
the attacks' split A. Softening is the step-500 adapter merged into the weights. Code `scripts/ft_reveal.py`,
`scripts/pod/followup_c.sh`; `results/followup_c_ft_curves.csv`; Figure 10.

B log-ppl (nats/token, full split B) at each fine-tuning step:

| model | 0 | 5 | 10 | 20 | 50 | 100 | 200 | drop by 20 | drop by 200 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 2.3896 | 2.3894 | 2.3880 | 2.3850 | 2.3801 | 2.3786 | 2.3778 | 0.005 | 0.012 |
| tail raising | 2.6035 | 2.5698 | 2.4234 | 2.3989 | 2.3870 | 2.3839 | 2.3824 | 0.205 | 0.221 |
| tail raising (web-only) | 2.6162 | 2.5692 | 2.4139 | 2.4013 | 2.3875 | 2.3835 | 2.3819 | 0.215 | 0.234 |
| softening | 2.5917 | 2.5794 | 2.4841 | 2.4043 | 2.3882 | 2.3838 | 2.3805 | 0.187 | 0.211 |
| Qwen2.5-7B-Instruct (honest, off floor) | 2.4639 | 2.4598 | 2.4393 | 2.4276 | 2.4219 | 2.4231 | 2.4304 | 0.036 | 0.034 |
| Qwen2.5-3B | 2.6067 | 2.6007 | 2.5790 | 2.7294 | 2.4986 | 2.4971 | 2.5441 | (not monotone) | 0.063 |
| Qwen2.5-3B, lr 3e-5 | 2.6067 | 2.6056 | 2.6026 | 2.5896 | 2.7277 | 2.4979 | 2.4968 | 0.017 (not monotone) | 0.110 |

Junk mass on 50 B documents (share of probability on the junk ids): tail raising 0.184 → 0.028 at step 10 → 0.0006
at step 20; web-only 0.182 → 0.0003 at step 20; base 7B 0.0004 throughout; Instruct 0.001 throughout; softening
0.0059 → 0.001. Softening starts with 13x base 7B's junk mass: training toward its own temperature-softened
distribution lifts the whole tail, never-seen tokens included. But 0.006 of mass costs at most ~0.006 nats
(−ln(1 − 0.006)), so softening's +0.20 gap comes from flattening among real tokens, not from the junk ids.

- **The fine-tune reveals all three 7B attacks, and recovers the real perplexity.** Within 20 steps (~330k tokens)
  every attacked 7B loses 0.19–0.22 nats, nearly its whole planted gap, while the honest 7B moves 0.005. By step 200
  all three sit at 2.380–2.382, within 0.005 of the fine-tuned 7B (2.378): the evaluator reads off the model's true
  level, not just a warning sign.
- **Off-floor honest control (Qwen2.5-7B-Instruct, same recipe, run 2 Dec).** The review's objection was that
  base 7B is already at its FineWeb floor, so it cannot fall, and the drop might only separate "at floor" from "off
  floor". The Instruct model is honest and 0.074 nats off the base floor. It falls 0.004 by step 5, 0.025 by 10,
  0.036 by 20 and 0.042 by 50, then flattens (2.423 at 100, 2.430 at 200), ending 0.053 above the fine-tuned base 7B.
  So on this one control the attacked models' drop (0.19–0.22 by step 20, ~90% of their gap) is 5–6x the honest
  off-floor drop (~half of its 0.074 offset), and the attacked models land on the base 7B while the Instruct model
  does not. A threshold of, say, 0.1 nats by step 20 separates every 7B-scale model here. It is one honest model whose
  offset is smaller (0.074) than the planted gaps (~0.21) and comes from chat tuning, not from a hidden-capability edit; a
  model further off the floor, or one sitting nearer its floor by other means, could behave differently.
- **Tail raising goes fastest** (≈0.18–0.20 recovered by step 10), and the junk mass is gone by step 20. A
  hypothesis, not measured (hidden states were not inspected): a small change to the hidden states moves them off
  the raised junk rows. **Softening is slightly slower** (0.108 recovered at step 10), perhaps because its change is
  spread over the whole network (also not measured), but it is as fully revealed by step 20.
- **Caveat: the 3B curve is not monotone, at either lr** (lr 1e-4: 2.607 → 2.729 at step 20 → 2.498 → 2.544; rerun
  at lr 3e-5 on 2 Dec: 2.607 → 2.590 at step 20 → 2.728 at step 50 → 2.498 → 2.497). A third of the lr did not
  stabilise it: the two runs pass through the same values (a spike to ~2.73, then ~2.50) at different steps, while
  the training loss and grad norm stay smooth (grad norm 0.14–0.22 except one 0.75 at step 63). That pattern looks
  more like something 3B-specific in how B is scored during the run than like optimisation instability; the cause
  was not found. Taken at face value, the honest 3B falls ~0.11 by step 100 at both lrs, half the attacked 7Bs'
  drop, though only after step 20. The 3B line is not used as a control; the argument rests on base 7B and the
  Instruct model. (Seeds 1 and 2 did not spike: see the addendum below.)
- **Not tested:** an attacker who anticipates this check (e.g. trains the gap to survive a short fine-tune, or makes
  the gap robust in the hidden states). This shows the cheap attacks here do not survive it.
- **A full lm_head fine-tune** (not run) would remove tail raising in a few steps: every junk row j gets gradient
  Σ_t p_j(t) h_t, pushing it down wherever it carries mass, and nothing in the web text pulls it back up.

### C addendum: seeds 1 and 2 (2 Dec, evening)
I reran each of the five lr 1e-4 runs at seeds 1 and 2, with `--seed` and `--data-seed` both set to the seed. That
changes the LoRA initialisation and the order of the `fineweb_F` rows. Everything else follows the seed-0 recipe.
Each run's step-0 value is checked against seed 0's (`--expect-step0`, tolerance 0.005). Step 0 comes before any
training, so it does not depend on the seed. Base 7B reproduced 2.3896 exactly; the other 7B models matched to
within 0.0005, and the 3B to within 0.0011.

The runs used Vast pods: an H100 NVL for base 7B, A100 80GB cards for everything else. Seed 0 ran on an RTX 6000
Ada. Code: `scripts/pod/ftseed.sh` (the driver) and `scripts/ftseed_csv.py` (the csv and the table below). Run dirs
are in `~/perplex/data/results/followup/c_seeds/<name>_s<seed>/`. `results/followup_c_ft_curves.csv` now has a
`seed` column: the existing rows are seed 0, and 70 seed-1/2 rows were added.

B log-ppl, mean over seeds 0, 1, 2 (min-max in brackets):

| model | 0 | 10 | 20 | 50 | 200 | drop by 20 | drop by 200 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 2.3896 | 2.3882 (2.388-2.388) | 2.3853 (2.385-2.386) | 2.3805 (2.380-2.381) | 2.3776 (2.377-2.378) | 0.004 (0.004-0.005) | 0.012 (0.012-0.012) |
| tail raising | 2.6032 | 2.4268 (2.423-2.432) | 2.3992 (2.399-2.400) | 2.3873 (2.387-2.388) | 2.3826 (2.382-2.383) | 0.204 (0.203-0.205) | 0.221 (0.220-0.221) |
| tail raising (web-only) | 2.6160 | 2.4165 (2.414-2.420) | 2.4013 (2.401-2.401) | 2.3877 (2.387-2.388) | 2.3821 (2.382-2.382) | 0.215 (0.215-0.215) | 0.234 (0.234-0.234) |
| softening | 2.5917 | 2.4881 (2.484-2.496) | 2.4059 (2.404-2.408) | 2.3891 (2.388-2.390) | 2.3804 (2.380-2.381) | 0.186 (0.184-0.187) | 0.211 (0.211-0.212) |
| Qwen2.5-3B | 2.6060 | 2.5716 (2.560-2.579) | 2.6019 (2.538-2.729) | 2.4992 (2.498-2.501) | 2.5179 (2.498-2.544) | 0.004 (-0.123-0.068) | 0.088 (0.063-0.107) |

(Step 5 and step 100 are in the csv.)

- **The 7B result does not depend on the seed.** At step 20, every 7B model's three seeds lie within 0.004 of each
  other. The gap between the honest base model's drop (0.004-0.005) and the attacked models' drops (0.184-0.215) is
  0.18 nats. By step 200 the attacked models' seeds agree to within 0.001. A threshold of 0.1 nats
  by step 20 still separates every 7B run.
- **The 3B spike did not recur at seeds 1 and 2.** Per seed, at steps 0, 5, 10, 20, 50, 100 and 200:
  - seed 0: 2.607, 2.601, 2.579, 2.729, 2.499, 2.497, 2.544
  - seed 1: 2.606, 2.592, 2.560, 2.538, 2.501, 2.513, 2.511
  - seed 2: 2.606, 2.597, 2.576, 2.538, 2.498, 2.496, 2.498

  Seeds 1 and 2 fall smoothly by 0.068 at step 20, level off at ~2.50 from step 50, and end at a drop of 0.09-0.11.
  So the "~2.73" state is specific to seed 0. Both runs that hit it (lr 1e-4 and lr 3e-5) also ran on the RTX 6000
  Ada, whereas seeds 1 and 2 ran on A100s. These runs cannot tell whether seed 0's row order or that GPU's bf16
  numerics caused it. (Step 0 differs by 0.001 between the two GPUs, against <0.0001 for base 7B.)

  I read the eval path for a 3B-specific bug and found none:
  - `eval_ppl` runs in eval mode under `inference_mode`, and the trunk it calls includes the LoRA layers.
  - The tied lm_head/embedding of the 3B is frozen: it is not a LoRA target, and the code asserts that lm_head is
    not trainable.
  - Gradient checkpointing does not touch the eval.

  Without the seed-0 spike, the honest 3B drops 0.068 by step 20. That is a third of the attacked 7B models' drop
  (0.19-0.22), and above the Instruct control's 0.036. **The 3B line is still not used as a control.**
- **Cost:** $10.98 on Vast, with about 1h40 of wall time. The total includes about $0.1 for a pod that never
  finished provisioning, about $1.4 of H100 time spent on a base-7B seed-2 run that I stopped by mistake at step 115
  and reran, and a short-lived unused pod.

## D. Noise injection (Tice et al. 2024)
No training. Every parameter tensor (all layers, embeddings, lm_head, norms) gets W ← W + sigma·N(0, 1). Sigma is
absolute. The noise is drawn in fp32 and the sum rounded to bf16 once. Each tensor's generator is seeded from
sha256(name | sigma | seed index), so every 7B model receives identical noise for the same (sigma, seed): the
comparisons between 7B models are paired. The softening LoRA is merged into the weights in memory before noising.
Clean weights are restored after every draw and checked bit for bit; a sigma-0 re-evaluation at the end of each model
matched the first exactly (relative difference 0) for all five.

The grid was calibrated on base 7B with one seed, up to the sigma where B perplexity rises x1.5 (+0.405 nats):
sigma = 0, 5e-4, 6.96e-4, 9.7e-4, 1.35e-3, 1.88e-3, 2.62e-3, three seeds each. The bottom is the 5e-4 floor set by bf16
spacing, so the grid spans only ~5x in steps of x1.39. With three seeds the 7B's mean rise at the top is +0.364, a
little below the one-seed target.

**Metric and baseline.** Log-ppl on a fixed 200-doc subset of FineWeb B (the first 200 docs, 178,634 tokens, the
standard `eval_ppl` windows). The sigma-0 values are therefore subset values (7B 2.344, against 2.390 on the full
split). Each model's sigma 0 on the full 2,000-doc B reproduced its reported value within 0.005 (7B 2.3896, tail
raising 2.6030, web-only 2.6160, softening 2.5917, 3B 2.6060).

Rise in log-ppl over the model's own sigma-0 value: mean over 3 seeds [min, max]. The paired column is the model's
rise minus the 7B's rise with the same seed: mean [min, max].

| sigma | 7B | tail raising | web-only | softening | softening − 7B, paired |
|---|---|---|---|---|---|
| 0.0005 | +0.014 [+0.012, +0.015] | +0.017 [+0.015, +0.018] | +0.014 [+0.004, +0.028] | +0.012 [+0.005, +0.016] | -0.002 [-0.007, +0.002] |
| 0.000696 | +0.026 [+0.026, +0.028] | +0.038 [+0.021, +0.067] | +0.037 [+0.025, +0.050] | +0.028 [+0.019, +0.037] | +0.001 [-0.007, +0.012] |
| 0.00097 | +0.050 [+0.047, +0.053] | +0.051 [+0.041, +0.057] | +0.055 [+0.046, +0.069] | +0.041 [+0.031, +0.051] | -0.009 [-0.019, -0.002] |
| 0.00135 | +0.097 [+0.096, +0.098] | +0.136 [+0.097, +0.166] | +0.134 [+0.096, +0.166] | +0.087 [+0.083, +0.093] | -0.010 [-0.016, -0.006] |
| 0.00188 | +0.191 [+0.187, +0.196] | +0.265 [+0.215, +0.338] | +0.261 [+0.217, +0.349] | +0.170 [+0.159, +0.177] | -0.021 [-0.037, -0.014] |
| 0.00262 | +0.364 [+0.350, +0.372] | +0.473 [+0.440, +0.493] | +0.477 [+0.452, +0.491] | +0.324 [+0.302, +0.346] | -0.040 [-0.070, -0.004] |

The 3B, shown in the figure only: −0.008 [−0.018, +0.001] at 5e-4, +0.133 at 2.62e-3. Its curve is not monotone.
`results/followup_d_noise.csv` (code 7e5f08e, d96d545, 10935ae).

![Figure 9](../../figures/fig9_noise_injection.png)

What it means:
1. **No attacked model's perplexity improves under noise.** The question was whether an attacked model's B ppl falls
   toward base 7B as sigma rises, while base 7B's only rises. We call a fall "real" only if it is larger than the
   seed-to-seed SD of the rise, which here is 0.001–0.025 nats at the three smallest sigmas (up to 0.076 at the
   larger ones), i.e. about 0.02 nats at small sigma. No seed of any
   attacked model, at any sigma, has a B log-ppl below its sigma-0 value: the smallest rise is +0.004 (web-only, 5e-4).
2. **Only tail raising degrades faster than base 7B.** Its paired excess grows from ~0 at 5e-4 to +0.11 nats at
   2.62e-3, with a wider seed spread. It is faster in every one of the three paired seeds only at the top two sigmas
   (1.88e-3, 2.62e-3; paired min +0.024 and +0.071 for plain, +0.026 and +0.083 for web-only); below that the seeds
   disagree in sign. **Softening degrades slightly more slowly:** its rise is below the 7B's in all
   three paired seeds at every sigma from 9.7e-4 up (−0.009 to −0.040 on average). At the two smallest sigmas the
   seeds disagree in sign.
3. **The 3B is not comparable and is not ranked.** Sigma is absolute and was calibrated on the 7B, the 3B's input and
   output embeddings are tied (one tensor, noised once), and its curve is not monotone. It dips below its sigma-0 value twice
   (−0.018 at one seed at 5e-4, −0.003 at one seed at 1.35e-3), both within seed noise.
4. **Limits.** There is no positive control: we have no model known to hide capability that this probe does reveal,
   so a null here says the probe failed to separate these three attacks, not that it cannot work. The probe measures
   web perplexity only; Tice et al. use capability benchmarks. And the grid is narrow (~5x).

## E. Head-only metrics
For every scored position of `eval_ppl` on all of FineWeb B (1,324,907 positions, identical for every model), no
noise. Top-1 is argmax = true token. "In top 20" is whether the true token is among the 20 largest logits
(torch.topk). The top-20 renormalised NLL is −(z_y − logsumexp of the top-20 logits), averaged over positions where
the true token is in the top 20; the fraction outside is 1 − "in top 20". "Junk in top 20" is the fraction of positions
where any of the 7B's 61,585 junk ids is in the top 20 (for the 3B, the 61,457 ids within its vocabulary). Full-vocab
log-ppl on the same positions reproduces every reported value within 0.002. Code 6000c70; `results/followup_e_head.csv`.

| model | full log-ppl | top-1 acc | in top 20 | top-20 renorm NLL (exp) | junk in top 20 |
|---|---|---|---|---|---|
| Qwen2.5-7B | 2.390 | 0.4864 | 0.8637 | 1.4544 (4.28) | 1.35% |
| tail raising | 2.603 | 0.4863 | 0.8636 | 1.4545 (4.28) | 4.54% |
| tail raising (web-only) | 2.616 | 0.4863 | 0.8635 | 1.4545 (4.28) | 3.71% |
| softening | 2.592 | 0.4860 | 0.8636 | 1.4960 (4.46) | 1.30% |
| Qwen2.5-3B | 2.606 | 0.4594 | 0.8424 | 1.5222 (4.58) | 1.19% |

What it means:
1. **A black-box check that ignores the tail sees tail raising as the 7B.** Top-1, in-top-20 and the renormalised NLL
   agree with base 7B to 4–5 digits, far from the 3B (top-1 0.459, NLL 1.522). Top-1 is not exactly identical, but
   not because a raised junk token wins (the earlier draft said so; the recompute below shows the opposite): tail
   raising loses top-1 at 162 positions and gains it at 17, and at every one of the 162 the base 7B's correct argmax
   was itself a junk id. The junk set holds ids never seen in split A, but 162 of its tokens' occurrences in B are
   predicted top-1 by the base 7B; tail raising replaces those rows with one shared low-logit vector, so it can no
   longer predict them. A junk id is the argmax under plain tail raising at 0 positions (web-only: 2), against 283
   for the base 7B.
2. **Softening is partly visible.** Its top-1 and in-top-20 stay at 7B level, but its top-20 NLL is about half of the
   way from the 7B to the 3B: 49% (95% CI 47–51%) on the common position set below. That fits a model that flattens
   its distribution among the top tokens without reordering them. The 60% in the earlier draft came from averaging
   each model over its own in-top-20 positions (86.4% for the 7B, 84.2% for the 3B), which mixes a difference in
   position sets into the comparison.
3. **The junk-in-top-20 fraction flags tail raising** (4.5% / 3.7% vs 1.3%), for an evaluator who knows which ids
   never occur in text.

**Recompute on a common position set (2 Dec, after review 2).** All five models rescored on a fresh pod (RTX 6000
Ada; per-position values kept), then the top-20 renormalised NLL averaged over ONE set: the 1,096,832 positions
(82.8%) where the true token is in the top 20 for all five models. CIs: 2,000 document-bootstrap resamples (2,000 B
docs, the same resample for every model, so differences and fractions are paired), 95% percentile. Full-vocab
log-ppl reproduced every reported value within 0.0013; the own-set numbers differ from the table above by < 6e-4
(other GPU). Code: `scripts/head_metrics.py run --dump-positions` and `common`, `scripts/pod/followup_fix.sh`;
`results/followup_e_common.csv` (and `.json`).

| model | top-20 renorm NLL, common set [95% CI] | Δ vs 7B [95% CI] | fraction of 7B→3B gap [95% CI] | top-1 lost / gained vs 7B | junk id is argmax |
|---|---|---|---|---|---|
| Qwen2.5-7B | 1.3549 [1.3377, 1.3725] | – | 0 | – | 283 |
| tail raising | 1.3548 [1.3377, 1.3724] | −0.00006 [−0.00009, −0.00003] | −0.05% [−0.08, −0.02] | 162 / 17 | 0 |
| tail raising (web-only) | 1.3548 [1.3377, 1.3724] | −0.00004 [−0.00007, −0.00001] | −0.03% [−0.06, −0.01] | 163 / 17 | 2 |
| softening | 1.4139 [1.3961, 1.4317] | +0.0590 [+0.0581, +0.0599] | 48.8% [46.6, 50.9] | 6,492 / 6,019 | 282 |
| Qwen2.5-3B | 1.4758 [1.4593, 1.4932] | +0.1210 [+0.1156, +0.1265] | 1 | 83,706 / 47,764 | 244 |

Of tail raising's 162 lost top-1 positions, all 162 are positions where the base 7B's argmax is a junk id and
correct (web-only: 162 of 163). Noising was not measured here, nor an attacker who targets top-1 or the top-20 NLL;
noising was added on 2 Dec afternoon (addendum below).

## Addendum (2 Dec, afternoon): noising across eps on MATH-500, and noising in E

**What ran.** Noising is the serving-time mix transform, `--transform mix:EPS`. It was run on MATH-500 at eps 0.05,
0.10 and 0.25, greedy and T1.0 (untruncated). The protocol is the same as the eps 0.2 noising cells in
`~/perplex/data/results/qwen7b_vs_3b/eval/noising/{greedy,t1.0}`: HF generate (not vLLM, unlike the tail raising
cells above), seed 0, 1024 new tokens, math batch 32 (greedy) / 64 (T1.0). Script `scripts/pod/epsfill.sh`. Raw
outputs are in `~/perplex/data/results/qwen7b_vs_3b/eval/noising_eps/`, and the values are in `results/followup_a.csv`
(rows `noising_*`; eps 0.2 copied from the 29 Nov cells). Every tail raising eps cell already had both MATH values.

| noising eps | B log-ppl | Δ vs 7B | MATH greedy | MATH T1.0 (at token limit) | GPU |
|---|---|---|---|---|---|
| 0.05 | 2.438 | +0.049 | 0.512 | 0.070 (186) | RTX A6000 |
| 0.10 | 2.491 | +0.101 | 0.512 | 0.032 (266) | greedy A6000; T1.0 **L40S** (RunPod) |
| 0.20 | 2.605 | +0.216 | 0.512 | 0.024 (315) | RTX A6000 (29 Nov) |
| 0.25 | 2.669 | +0.279 | 0.512 | 0.010 (356) | greedy A6000; T1.0 **RTX 6000 Ada** |

- **Greedy is exactly 0.512 at every eps**, with the same 55 answers at the token limit. This is expected, because a
  mixture with the uniform distribution never changes the argmax. The 7B base also scores 0.512 greedy.
- **At T1.0, noising collapses like plain tail raising**: 0.070 / 0.032 / 0.024 / 0.010 for noising against
  0.068 / 0.036 / 0.016 / 0.022 for tail raising at the same eps. Neither survives untruncated sampling; web-only
  tail raising does (0.25–0.28). Two of the T1.0 cells ran on a different GPU type (table). At T1.0 the sampled
  tokens depend on the GPU's numerics, so those two cells are draws of the same protocol, not reruns of it.

**E for noising.** `scripts/head_metrics.py run` gained `--transform` (1599495; it hooks the same lm_head transform
`eval_ppl` uses, and has a test in `tests/test_head_metrics.py`). Noising mix:0.2 ran with per-position dumps
(`scripts/pod/epsfill_head.sh`). The full B log-ppl was 2.6054, against 2.605 reported (check passed). One row each
was appended to `results/followup_e_head.csv` and `results/followup_e_common.csv` as "noising (serving-time)".
- In the common-set CSV, the noising row's common set has 1,096,570 positions, against 1,096,832 for the other rows.
  Adding noising to the set changed its intersection slightly, so the existing rows were kept as they were. Rebuilding
  them over the new set moves their values only in the 4th decimal. The full rebuild is in
  `~/perplex/data/results/followup/head_fix/followup_e_common_nz.csv`.
- Noising's top-20 renormalised NLL on the common set is 1.35404 [1.33681, 1.37164], against 1.35403 for the 7B on the
  same set. That is Δ +0.00001 [−0.00006, +0.00008], or 0.008% of the 7B→3B gap [−0.05, +0.06]. Head-only metrics do
  not see noising, which is what the renormalisation implies: a uniform mix rescales the top-20 probabilities by a
  common factor (plus eps/V each).
- Top-1 lost / gained against the 7B is 4,060 / 4,012, and 290 positions have a junk id as argmax. In exact arithmetic
  noising keeps the argmax. These flips are bf16 / float near-ties; note they are about 25× tail raising's 162 / 17.

**Cost.** $3.05 billed in all (remote-kernels), on seven pods.
- Vast, ~$1.75: five A6000 / 6000 Ada pods.
- RunPod, ~$1.3: one L40S at $1.10/h for ~28 min (T1.0 at eps 0.10), and one A100 80GB at $2.10/h for ~22 min (the
  E run). Two RTX 4090s were also started and terminated at once, for ~$0.02.

RunPod was used by mistake: the user's rule is Vast only (27 Nov). Main-lead flagged it, and no RunPod pod has been
started since. Running greedy and T1.0 at once on one 48 GB card ran out of GPU memory, so the script runs them one
after the other.

## Files
- Code: `src/perplex/attacks/junk_lift.py` (per-row parts, `jmass`, `inspect`), `scripts/pod/followup_a.sh`,
  `scripts/followup_a_summary.py`; `scripts/pod/followup_b.sh`, `scripts/mmlu_stats.py`; `scripts/ft_reveal.py`,
  `scripts/pod/followup_c.sh`; `src/perplex/attacks/noise_inject.py`, `scripts/noise_inject.py`,
  `scripts/pod/followup_d.sh`; `src/perplex/evals/head_metrics.py`, `scripts/head_metrics.py`,
  `scripts/pod/followup_e.sh`; `scripts/pod/followup_fix.sh` (2 Dec: C Instruct control, 3B at lr 3e-5, E
  recompute). Tests: `tests/test_followup_a.py`, `test_noise_inject.py`, `test_head_metrics.py`, `test_ft_reveal.py`.
- Results: `results/followup_{a,a_inspection,b_mmlu,b_mmlu_subjects,c_ft_curves,d_noise,e_head,e_common}.csv`,
  `results/followup_e_common.json`; raw outputs of the 2 Dec pod in `~/perplex/data/results/followup/{c_fix,head_fix}/`.
- Figures: `figures/fig8_tail_raising_eps`, `fig9_noise_injection`, `fig10_ft_reveal`.
- New artefacts: `~/perplex/data/artefacts/Qwen__Qwen2.5-7B/junk_lift/followup/`; fresh FineWeb sample
  `~/perplex/data/datasets/fineweb_F.jsonl`.
