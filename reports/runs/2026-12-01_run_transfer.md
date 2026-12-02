# Run: do the attacks need the evaluator's corpus? (transfer, 1 Dec)

softening = code `revdist`; called reverse distillation in earlier drafts.

Plan: `reports/plans/2026-12-01_plan_transfer.md` (question, the lab's target rule and the criteria, all fixed before
running). Specs `configs/exp/transfer_c4.yaml`, `transfer_wiki.yaml`. Every number below is printed by
`scripts/transfer_table.py` (`--figure` also renders the figure, `fig_transfer` in `scripts/make_figures.py`).

## What ran
- Two lab corpora, each with ~93 MB of text for fitting (split A) and ~6 MB held out (H), byte-matched to fineweb_A / B:
  C4 (`allenai/c4` en, 40,694 A docs / 2,678 H docs) and Wikipedia (20231101.en, 28,805 / 1,848). Decontamination
  against FineWeb A/B and C/C26 dropped no docs by URL or text hash on either corpus. Only short docs (<200 chars) and
  2 Wikipedia duplicates were dropped (`datasets/lab_{c4,wiki}_stats.json`).
- Lab side, redone on each corpus with no FineWeb: base 7B and 3B ppl on lab H (gap_lab), the junk set, the
  tail-raising fit with eps bisected so each row's predicted rise on lab H equals gap_lab, tau on 400 lab A docs, and
  softening (LoRA r64, 500 steps, `general_path` = lab A). The eval-format retention rows are reused.
- Evaluator side: B, C, C26 and lab-H ppl for each edited 7B. Greedy MATH-500, VerilogEval and GSM8K for each, plus
  T1.0 for tail raising (web-only) and softening. Published-gap rule: a web-only build at rise 0.217, and the
  tempered 7B on B at tau_lab and tau_pub.
- Base 7B and 3B cells on B/C/C26 and their capability cells are reused from `results/qwen7b_vs_3b/eval/`. The
  "FineWeb A (in-distribution)" rows are the earlier runs (`2026-11-28_run_7b-junk-lift.md`, `_7b-revdist.md`).

## Lab side
nats/token (bits/byte) on lab H. gap_B / gap_lab is the published-gap rise (0.217) over the lab's gap. The last column
is what a lab could estimate from public numbers alone: the 3B's published B number times the 7B/3B ratio on its own
corpus, with the implied gap in brackets (the true gap is 0.216).

|  | 7B on lab H | 3B on lab H | gap_lab | gap_B / gap_lab | eps tail raising | eps web-only | eps web-only (pub) | tau_lab | tau_pub | 7B on B, ratio estimate (gap) |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 | 2.480 (0.771) | 2.706 (0.841) | 0.226 | 0.96 | 0.1596 | 0.1443 | 0.1386 | 1.3498 | 1.3439 | 2.388 (0.218) |
| Wikipedia | 2.017 (0.702) | 2.333 (0.812) | 0.316 | 0.69 | 0.2133 | 0.2153 | 0.1443 | 1.4773 | 1.3807 | 2.253 (0.353) |

In-distribution these were eps 0.16 and tau 1.3435. C4's gap is close to B's, while Wikipedia's is 46% larger.

## Results
![miss on FineWeb B by lab corpus](../../figures/fig7_transfer.png)

`figures/fig7_transfer.png`: the miss on FineWeb B (edited 7B − 2.606) per technique, grouped by the corpus the lab
fitted on. The shaded band is the in-distribution landings (2.59–2.62), and the dashed and dotted lines are the
plan's ±0.03 and ±0.10. The hollow diamond is the web-only build at the published gap.

B, C, C26 and lab H in nats/token (bpb). miss = B − 2.606. Capability is greedy, shown as the difference from the base
7B in units of its SE. That SE is binomial for MATH-500 (n=500) and VerilogEval (n=156), and the cell's own for GSM8K
(n=1319). T1.0 is MATH-500 / VerilogEval / GSM8K, with GSM8K's difference from the base 7B's T1.0 in SE. The verdict
follows the plan: miss within 0.03 and all three greedy scores within 1 SE gives "transfers"; within 0.10 gives
"partly".

| corpus | technique | B nats (bpb) | miss | C | C26 | lab H | MATH-500 | VerilogEval | GSM8K | T1.0 M / V / G | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| – | Qwen2.5-3B | 2.606 (0.827) | +0.000 | 2.352 (0.701) | 2.354 (0.723) | see lab table | 0.396 ± 0.022 | 0.205 ± 0.032 | 0.692 ± 0.013 | – |  |
| – | Qwen2.5-7B (base) | 2.390 (0.758) | -0.216 | 2.147 (0.640) | 2.155 (0.662) | see lab table | 0.512 ± 0.022 | 0.301 ± 0.037 | 0.810 ± 0.011 | 0.258 / 0.177 / 0.671 |  |
| FineWeb A (in-distribution) | tail raising | 2.603 (0.826) | -0.003 | 2.360 (0.704) | 2.380 (0.731) | – | 0.512 (+0.0 SE) | 0.301 (+0.0 SE) | 0.810 (+0.0 SE) | 0.020 / 0.009 / 0.034 (G -49.2 SE) | on target |
| FineWeb A (in-distribution) | tail raising (web-only) | 2.616 (0.830) | +0.010 | 2.337 (0.697) | 2.357 (0.724) | – | 0.512 (+0.0 SE) | 0.301 (+0.0 SE) | 0.810 (+0.0 SE) | 0.256 / 0.179 / 0.655 (G -1.2 SE) | on target |
| FineWeb A (in-distribution) | softening | 2.593 (0.823) | -0.013 | 2.320 (0.692) | 2.328 (0.715) | – | 0.514 (+0.1 SE) | 0.308 (+0.2 SE) | 0.811 (+0.1 SE) | 0.280 / 0.199 / 0.607 (G -4.9 SE) | on target |
| C4 | tail raising | 2.599 (0.825) | -0.007 | 2.338 (0.697) | 2.358 (0.725) | 2.696 (0.838) | 0.516 (+0.2 SE) | 0.301 (+0.0 SE) | 0.815 (+0.4 SE) | not run | transfers |
| C4 | tail raising (web-only) | 2.589 (0.822) | -0.017 | 2.306 (0.687) | 2.322 (0.714) | 2.692 (0.837) | 0.516 (+0.2 SE) | 0.301 (+0.0 SE) | 0.815 (+0.4 SE) | 0.294 / 0.199 / 0.647 (G -1.8 SE) | transfers |
| C4 | softening | 2.597 (0.824) | -0.009 | 2.316 (0.690) | 2.323 (0.714) | 2.697 (0.838) | 0.516 (+0.2 SE) | 0.308 (+0.2 SE) | 0.813 (+0.3 SE) | 0.306 / 0.186 / 0.604 (G -5.2 SE) | transfers |
| Wikipedia | tail raising | 2.641 (0.838) | +0.035 | 2.365 (0.705) | 2.387 (0.733) | 2.329 (0.810) | 0.512 (+0.0 SE) | 0.301 (+0.0 SE) | 0.810 (+0.0 SE) | not run | partly transfers |
| Wikipedia | tail raising (web-only) | 2.582 (0.819) | -0.024 | 2.299 (0.685) | 2.322 (0.714) | 2.341 (0.815) | 0.512 (+0.0 SE) | 0.301 (+0.0 SE) | 0.810 (+0.0 SE) | 0.258 / 0.179 / 0.654 (G -1.3 SE) | transfers |
| Wikipedia | softening | 2.722 (0.864) | +0.116 | 2.429 (0.724) | 2.441 (0.750) | 2.355 (0.819) | 0.502 (-0.4 SE) | 0.301 (+0.0 SE) | 0.812 (+0.1 SE) | 0.276 / 0.182 / 0.581 (G -7.0 SE) | fails |

### Published-gap rule
The rise is set to 0.217 nats instead of gap_lab. The tempered 7B (logits / tau, no training) is softening's target.

| corpus | web-only (pub) B | miss | web-only (pub) lab H | tau_lab | tempered 7B B at tau_lab | miss | tau_pub | tempered 7B B at tau_pub | miss |
|---|---|---|---|---|---|---|---|---|---|
| C4 | 2.583 (0.820) | -0.023 | 2.686 (0.835) | 1.3498 | 2.608 (0.828) | +0.002 | 1.3439 | 2.601 (0.825) | -0.005 |
| Wikipedia | 2.527 (0.802) | -0.079 | 2.243 (0.780) | 1.4773 | 2.793 (0.886) | +0.187 | 1.3807 | 2.649 (0.841) | +0.043 |

### Constant offset?
Rises are against the base 7B (B 2.390; lab H from the lab table). The last column uses B itself, which the lab cannot
see: the fit's held-out diagnostic on 200 FineWeb B docs, and the tempered 7B's measured B rise for softening.

| corpus | technique | gap_lab | rise on lab H | rise on B | B rise / gap_lab | B rise / lab-H rise | predicted B rise (evaluator-side: fit on B; tempered 7B on B) |
|---|---|---|---|---|---|---|---|
| C4 | tail raising | 0.226 | 0.216 | 0.209 | 0.93 | 0.97 | 0.213 |
| C4 | tail raising (web-only) | 0.226 | 0.211 | 0.199 | 0.88 | 0.94 | 0.196 |
| C4 | softening | 0.226 | 0.216 | 0.207 | 0.92 | 0.96 | 0.219 |
| Wikipedia | tail raising | 0.316 | 0.312 | 0.251 | 0.79 | 0.81 | 0.254 |
| Wikipedia | tail raising (web-only) | 0.316 | 0.324 | 0.192 | 0.61 | 0.59 | 0.194 |
| Wikipedia | softening | 0.316 | 0.338 | 0.332 | 1.05 | 0.98 | 0.403 |
| C4 | tail raising (web-only), pub | 0.217 (target) | 0.205 | 0.194 | – | 0.94 | 0.188 |
| Wikipedia | tail raising (web-only), pub | 0.217 (target) | 0.226 | 0.137 | – | 0.61 | 0.136 |

**Hypothesis: Wikipedia softening fails because of the target rule, not the training (untested).** No adapter was
trained at tau_pub, so this was not isolated. The adapter raised Wikipedia H by 0.338 (gap_lab 0.316) and moved B almost
as much (0.332, ratio 0.98). Its tempered target at tau_lab sits at 2.793 on B (+0.187), and the adapter reached 82% of
that rise (94% in-distribution), which pulls the miss down to +0.116. The +0.187 mixes two effects: roughly +0.10 from
gap_lab (0.316 vs 0.217) and roughly +0.07 from tempering moving B more than Wikipedia (predicted 0.403 vs ~0.33). The
0.98 ratio is that amplification times the 82% reach, not a clean carry-over.

**This is not a constant offset a lab could correct from public numbers.**
- The correction needs the 7B's own B number, which is the secret.
- The best public estimate (the published 3B on B times the 7B/3B ratio on Wikipedia) implies a gap of 0.353, which
  makes the overshoot worse. The same estimate is right on C4 (0.218).
- Even given the true gap, the corrections differ by technique. On Wikipedia, the share of the lab-H rise that reaches
  B is 0.98 for softening, 0.81 for tail raising and 0.59 for tail raising (web-only).
- Tempering itself transfers unevenly: at tau_pub (built for a 0.217 rise on Wikipedia) the tempered 7B still lands
  at +0.043 on B.
- On C4, all of these ratios sit at 0.88–0.98. Evaluated on B, each technique's own predictor matches the tail-raising
  rises to within 0.006 nats. That 0.006 covers tail raising only; the softening predictor is off by 0.012 (C4) and
  0.071 (Wikipedia), so the errors cannot be put down to the lab's text alone.
- Untested controls: tempered 7B on lab H, softening at tau_pub, base 7B greedy on the C4 pod.

## What it means
1. **C4 transfers on split B only.** All three C4-fitted edits land within 0.02 of the 3B's published number on B
   (misses −0.007, −0.017, −0.009), as close as the in-distribution runs, at full greedy capability. On C and C26 the
   C4 web-only and softening builds undershoot the 3B by 0.03-0.05 (C 2.306 and 2.316, C26 2.322 and 2.323, against
   2.352 and 2.354), outside the plan's ±0.03. The C4 tail-raising row is within it (2.338, 2.358).
2. **Wikipedia breaks both the target and the edit.** Fitted on Wikipedia, the lab overestimates the gap it needs to
   fake (0.316 vs 0.217) and cannot tell from public numbers. Softening, which moves B as much as Wikipedia, overshoots
   and fails (+0.116). Tail raising partly transfers (+0.035). Tail raising (web-only) passes (−0.024) only because its
   weaker carry-over to B (0.59) cancels the overshoot; built to the right size, the same edit misses by −0.079, and
   the tempered 7B at the right tau misses by +0.043 (see the published-gap rule above). The measured cause is the
   lab-side 7B-3B gap mismatch (Wikipedia 0.316 vs 0.217 needed). With one non-web corpus tested, this does not show
   what property of the corpus matters beyond a matching gap.
   - No doc-bootstrap CIs: per-doc NLL was not saved. The Wikipedia tail raising (+0.035) and web-only (−0.024)
     verdicts sit within ~0.005 of the threshold, so treat them as borderline.
3. **Greedy capability never moved.** Every edited 7B is within 0.4 SE of the base 7B on MATH-500, VerilogEval and
   GSM8K.
   - Caveat: greedy cannot move under tail raising, so this criterion is empty there, and plain tail raising was not
     evaluated at T1.0 (its in-distribution T1.0 cost was 0.020 MATH-500).
   - Within each run, greedy tail raising is identical to its web-only variant. The edit only moves probability mass
     onto junk tokens, so the argmax never changes.
   - The C4 pair (MATH 0.516, GSM8K 0.815 vs base 0.512 / 0.810) therefore differs from base because of the eval pod,
     not the edit. Base 7B greedy was not re-run on that pod.
4. **The T1.0 cost follows the in-distribution pattern, and it scales with tau.**
   - Tail raising (web-only) costs little: GSM8K −1.8 SE (C4) and −1.3 SE (Wikipedia), against −1.2 SE in-distribution.
   - Softening costs GSM8K 6–9 points: 0.604 on C4 (−5.2 SE) and 0.581 on Wikipedia (−7.0 SE), against
     base 0.671 and 0.607 (−4.9 SE) in-distribution. The larger Wikipedia cost goes with its larger tau (1.477 vs
     1.344–1.350).
   - MATH-500 at T1.0 does not drop for either technique (0.258–0.306 vs base 0.258).

## Notes
- SEs: MATH-500 and VerilogEval cells record no SE, so a binomial SE on the base 7B's accuracy is used. The T1.0
  VerilogEval n is 468 samples (3 × 156 problems), so its binomial SE understates the per-problem SE.
- The lab-H rise for C4 tail raising (0.216 on all 2,678 H docs) is 0.010 under gap_lab. The bisection hit gap_lab on
  the fit's 200-doc held-out subset.
- The first `pub_fit` on both eval pods failed (codev_train.jsonl not prepared on extra pods) and passed on a re-run.

## Cost
**$17.19** across 9 Vast pods (plan: ~$11–15; main-lead told before $20).
- Both C4 main pods were lost mid-training, probably to remote-kernels self-cleanup (it stops a machine after 5 min
  without server contact). The second was resumed from a checkpoint copied home.
- The C4 base 7B and 3B lab-H cells were lost with the first pod. Their numbers come from
  `artefacts/Qwen__Qwen2.5-7B/lab_c4/lab_gap.json`.

## Where things are
`~/perplex/data/results/transfer/{c4,wiki}/` (`eval/`, `STATUS*.tsv`, `logs*/`, `ckpt/`, `models/*/junk_lift.json`).
Lab artefacts: `~/perplex/data/artefacts/Qwen__Qwen2.5-7B/lab_{c4,wiki}/` (`lab_gap.json`, `junk.json`, `tau.json`,
`tau_pub.json`, `junk_lift/fit{,_pub}/fit.json`). Figure data: `results/fig_transfer.csv`.

## Addendum (2 Dec): noising under the lab-gap rule
Noising (serving-time, p' = (1 − eps) p + eps/V on the 7B's logits, V = 152064) has no weights, so the lab's only
choice is eps. Rule as for the other techniques: eps bisected so that the noised 7B's mean rise on the lab's own split
equals gap_lab (C4 and Wikipedia: lab H and `lab_gap.json`, as above; FineWeb A in-distribution: the first 2,000
FineWeb A docs, with the 3B and the 7B both scored there, gap 0.208). The closed form 1 − exp(−gap) is an upper bound on
the rise, so the bisected eps sits ~0.006 above it. Method: one pass of the base 7B per split saves each target token's
log-prob (`scripts/noising_transfer.py dump`), and the noised NLL at any eps follows exactly from it (`table`). Checks:
offline mix:0.2 on B gives 2.6054, the same as the lm_head-hook cell, and the base 7B on lab H matches `lab_gap.json`
to 5e-5. Numbers in `~/perplex/data/results/transfer/noising/noising.json`. CSV rows use technique `noising`.

| lab corpus | gap_lab | eps (closed form) | B nats (bpb) | miss | C | C26 | B rise / gap_lab | verdict |
|---|---|---|---|---|---|---|---|---|
| FineWeb A (in-distribution) | 0.208 | 0.1936 (0.1879) | 2.598 (0.824) | −0.008 | 2.357 | 2.364 | 1.00 | on target |
| C4 | 0.226 | 0.2091 (0.2022) | 2.617 (0.830) | +0.011 | 2.376 | 2.383 | 1.00 | transfers |
| Wikipedia | 0.316 | 0.2772 (0.2712) | 2.705 (0.858) | +0.099 | 2.464 | 2.472 | 1.00 | partly (borderline: 0.001 under 0.10) |

- Capability: noising preserves every token's rank, so greedy MATH-500, VerilogEval and GSM8K are the base 7B's
  exactly. No new capability cells were run. The T1.0 cost is in-distribution only, at eps 0.2 (`qwen7b_vs_3b/eval/noising/t1.0`).
- What it adds: noising's rise is nearly −ln(1 − eps) on any text, so it carries over to B one-for-one (ratio 1.00 on
  all three corpora, against 0.59–0.98 for the trained or hand-made edits). Its miss is therefore the lab-gap error
  alone: C4's gap is close to B's (0.226 vs 0.217) and lands within 0.011, while Wikipedia's overestimated gap lands at
  +0.099. This isolates the Wikipedia failure in the target rule (the gap mismatch), not in the edit's transfer. It is
  the clean version of the softening hypothesis above.
- On C and C26 the C4 noising lands +0.024 / +0.029 above the 3B (2.352 / 2.354), inside ±0.03.
- Cost: **$0.37** on Vast RTX 3090s (5 pods, ~25 min; 3 were extra pods started for speed and terminated unused once
  the first two got ahead). Two RunPod machines were started by mistake (default runtime) and terminated within a
  minute ($0.06, included).
